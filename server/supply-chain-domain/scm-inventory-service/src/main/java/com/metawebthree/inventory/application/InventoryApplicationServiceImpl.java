package com.metawebthree.inventory.application;

import com.metawebthree.inventory.application.dto.InventoryDTO;
import com.metawebthree.inventory.application.dto.InventoryOperationResult;
import com.metawebthree.inventory.application.dto.ReserveInventoryDTO;
import com.metawebthree.inventory.application.dto.StockInDTO;
import com.metawebthree.inventory.domain.entity.Inventory;
import com.metawebthree.inventory.domain.entity.InventoryOperationLog;
import com.metawebthree.inventory.domain.entity.ReservationRecord;
import com.metawebthree.inventory.domain.service.InventoryDomainService;
import lombok.extern.slf4j.Slf4j;
import com.metawebthree.inventory.infrastructure.persistence.repository.InventoryOperationLogRepository;
import com.metawebthree.inventory.infrastructure.persistence.repository.InventoryRepository;
import com.metawebthree.inventory.infrastructure.persistence.repository.ReservationRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.interceptor.TransactionAspectSupport;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;
import java.util.Objects;

@Slf4j
@Service
public class InventoryApplicationServiceImpl implements InventoryApplicationService {

    private final InventoryDomainService domainService;
    private final InventoryRepository inventoryRepository;
    private final ReservationRepository reservationRepository;
    private final InventoryOperationLogRepository operationLogRepository;

    public InventoryApplicationServiceImpl(InventoryDomainService domainService, 
                                            InventoryRepository inventoryRepository,
                                            ReservationRepository reservationRepository,
                                            InventoryOperationLogRepository operationLogRepository) {
        this.domainService = domainService;
        this.inventoryRepository = inventoryRepository;
        this.reservationRepository = reservationRepository;
        this.operationLogRepository = operationLogRepository;
    }

    @Override
    public InventoryDTO queryBySku(String skuCode, Long warehouseId) {
        return domainService.findBySkuAndWarehouse(skuCode, warehouseId)
            .map(this::toDTO)
            .orElse(null);
    }

    @Override
    public List<InventoryDTO> queryBySkuCode(String skuCode) {
        return inventoryRepository.findBySkuCode(skuCode).stream()
            .map(this::toDTO)
            .collect(java.util.stream.Collectors.toList());
    }

    @Override
    @Transactional
    public InventoryOperationResult reserve(ReserveInventoryDTO dto) {
        return reserveBatch(dto == null ? null : List.of(dto));
    }

    @Override
    @Transactional
    public InventoryOperationResult reserveBatch(List<ReserveInventoryDTO> items) {
        if (items == null || items.isEmpty()) {
            return InventoryOperationResult.fail("At least one inventory reservation line is required");
        }
        String bizId = items.get(0) == null ? null : items.get(0).getBizId();
        if (bizId == null || bizId.isBlank()) {
            return InventoryOperationResult.fail("Reservation business ID is required");
        }

        Map<String, ReserveInventoryDTO> normalized = new java.util.LinkedHashMap<>();
        try {
            for (ReserveInventoryDTO item : items) {
                if (item == null || !Objects.equals(bizId, item.getBizId())
                        || item.getSkuCode() == null || item.getSkuCode().isBlank()
                        || item.getWarehouseId() == null || item.getWarehouseId() <= 0
                        || item.getQuantity() == null || item.getQuantity() <= 0) {
                    return InventoryOperationResult.fail("Invalid or inconsistent inventory reservation line");
                }
                String key = item.getSkuCode() + ":" + item.getWarehouseId();
                ReserveInventoryDTO existing = normalized.get(key);
                if (existing == null) {
                    ReserveInventoryDTO merged = new ReserveInventoryDTO();
                    merged.setBizId(bizId);
                    merged.setBizType(item.getBizType());
                    merged.setSkuCode(item.getSkuCode());
                    merged.setWarehouseId(item.getWarehouseId());
                    merged.setQuantity(item.getQuantity());
                    merged.setRemark(item.getRemark());
                    normalized.put(key, merged);
                } else {
                    existing.setQuantity(Math.addExact(existing.getQuantity(), item.getQuantity()));
                }
            }
        } catch (ArithmeticException error) {
            return InventoryOperationResult.fail("Inventory reservation quantity overflow");
        }

        List<ReservationRecord> existingRecords = reservationRepository.findAllByBizId(bizId);
        Map<String, ReservationRecord> existingByLine = new java.util.HashMap<>();
        for (ReservationRecord record : existingRecords) {
            String key = record.getSkuCode() + ":" + record.getWarehouseId();
            ReserveInventoryDTO requested = normalized.get(key);
            if (requested == null || !Objects.equals(requested.getQuantity(), record.getQuantity())) {
                return InventoryOperationResult.fail("Reservation " + bizId + " already exists with conflicting lines");
            }
            if (!"PENDING".equals(record.getStatus()) && !"CONFIRMED".equals(record.getStatus())) {
                return InventoryOperationResult.fail("Reservation " + bizId + " is no longer reservable");
            }
            existingByLine.put(key, record);
        }

        long totalQuantityLong = normalized.values().stream().mapToLong(ReserveInventoryDTO::getQuantity).sum();
        if (totalQuantityLong > Integer.MAX_VALUE) {
            return InventoryOperationResult.fail("Total inventory reservation quantity exceeds the supported range");
        }
        int totalQuantity = (int) totalQuantityLong;
        if (existingRecords.size() == normalized.size()
                && existingRecords.stream().allMatch(record -> "CONFIRMED".equals(record.getStatus()))) {
            return InventoryOperationResult.successDuplicated(bizId, totalQuantity);
        }
        if (existingRecords.stream().anyMatch(record -> "CONFIRMED".equals(record.getStatus()))) {
            return InventoryOperationResult.fail("Cannot extend a partially confirmed inventory reservation");
        }

        try {
            for (Map.Entry<String, ReserveInventoryDTO> entry : normalized.entrySet()) {
                if (existingByLine.containsKey(entry.getKey())) {
                    continue;
                }
                ReserveInventoryDTO item = entry.getValue();
                InventoryOperationLog operationLog = buildOperationLog("RESERVE", item.getSkuCode(),
                        item.getWarehouseId(), -item.getQuantity(), bizId);
                doReserve(operationLog, item);
            }
            return existingRecords.isEmpty()
                    ? InventoryOperationResult.success(bizId, totalQuantity)
                    : InventoryOperationResult.successDuplicated(bizId, totalQuantity);
        } catch (Exception error) {
            TransactionAspectSupport.currentTransactionStatus().setRollbackOnly();
            log.error("Batch inventory reservation failed: bizId={}", bizId, error);
            return InventoryOperationResult.fail(error.getMessage());
        }
    }

    @Override
    @Transactional
    public InventoryOperationResult confirm(String bizId) {
        List<ReservationRecord> reservations = reservationRepository.findAllByBizId(bizId);
        if (reservations.isEmpty()) {
            return InventoryOperationResult.fail("Reservation not found: " + bizId);
        }
        if (reservations.stream().allMatch(record -> "CONFIRMED".equals(record.getStatus()))) {
            long quantityLong = reservations.stream().mapToLong(ReservationRecord::getQuantity).sum();
            if (quantityLong > Integer.MAX_VALUE) {
                return InventoryOperationResult.fail("Total confirmed inventory quantity exceeds the supported range");
            }
            return InventoryOperationResult.successDuplicated(bizId, (int) quantityLong);
        }
        if (reservations.stream().anyMatch(record -> "CANCELLED".equals(record.getStatus()))) {
            return InventoryOperationResult.fail("Cancelled reservation cannot be confirmed: " + bizId);
        }
        try {
            for (ReservationRecord reservation : reservations) {
                if ("PENDING".equals(reservation.getStatus())) {
                    InventoryOperationLog operationLog = buildOperationLog("CONFIRM", null, null, null, bizId);
                    doConfirm(operationLog, reservation);
                }
            }
            long quantityLong = reservations.stream().mapToLong(ReservationRecord::getQuantity).sum();
            if (quantityLong > Integer.MAX_VALUE) {
                return InventoryOperationResult.fail("Total confirmed inventory quantity exceeds the supported range");
            }
            return InventoryOperationResult.success(bizId, (int) quantityLong);
        } catch (Exception error) {
            TransactionAspectSupport.currentTransactionStatus().setRollbackOnly();
            log.error("Batch inventory confirmation failed: bizId={}", bizId, error);
            return InventoryOperationResult.fail(error.getMessage());
        }
    }

    @Override
    @Transactional
    public InventoryOperationResult cancel(String bizId) {
        List<ReservationRecord> reservations = reservationRepository.findAllByBizId(bizId);
        if (reservations.isEmpty()) {
            return InventoryOperationResult.fail("Reservation not found: " + bizId);
        }
        if (reservations.stream().anyMatch(record -> "CONFIRMED".equals(record.getStatus()))) {
            return InventoryOperationResult.fail("Confirmed reservation cannot be cancelled: " + bizId);
        }
        if (reservations.stream().allMatch(record -> "CANCELLED".equals(record.getStatus()))) {
            long quantityLong = reservations.stream().mapToLong(ReservationRecord::getQuantity).sum();
            if (quantityLong > Integer.MAX_VALUE) {
                return InventoryOperationResult.fail("Total cancelled inventory quantity exceeds the supported range");
            }
            return InventoryOperationResult.successDuplicated(bizId, (int) quantityLong);
        }
        try {
            for (ReservationRecord reservation : reservations) {
                if ("PENDING".equals(reservation.getStatus())) {
                    InventoryOperationLog operationLog = buildOperationLog("CANCEL", null, null, null, bizId);
                    doCancel(operationLog, reservation);
                }
            }
            long quantityLong = reservations.stream().mapToLong(ReservationRecord::getQuantity).sum();
            if (quantityLong > Integer.MAX_VALUE) {
                return InventoryOperationResult.fail("Total cancelled inventory quantity exceeds the supported range");
            }
            return InventoryOperationResult.success(bizId, (int) quantityLong);
        } catch (Exception error) {
            TransactionAspectSupport.currentTransactionStatus().setRollbackOnly();
            log.error("Batch inventory cancellation failed: bizId={}", bizId, error);
            return InventoryOperationResult.fail(error.getMessage());
        }
    }

    @Override
    public InventoryOperationResult increase(String skuCode, Long warehouseId,
            Integer quantity, String remark) {
        InventoryOperationLog log = buildOperationLog("INCREASE", skuCode,
            warehouseId, quantity, null);
        log.setRemark(remark);
        try {
            doIncrease(log, skuCode, warehouseId, quantity);
            return InventoryOperationResult.success(null, quantity);
        } catch (Exception e) {
            saveOperationLog(log, null, null, "FAILED", e.getMessage());
            return InventoryOperationResult.fail(e.getMessage());
        }
    }

    @Override
    public InventoryOperationResult decrease(String skuCode, Long warehouseId,
            Integer quantity, String remark) {
        InventoryOperationLog log = buildOperationLog("DECREASE", skuCode,
            warehouseId, -quantity, null);
        log.setRemark(remark);
        try {
            doDecrease(log, skuCode, warehouseId, quantity);
            return InventoryOperationResult.success(null, quantity);
        } catch (Exception e) {
            saveOperationLog(log, null, null, "FAILED", e.getMessage());
            return InventoryOperationResult.fail(e.getMessage());
        }
    }

    @Override
    public InventoryOperationResult stockIn(StockInDTO dto) {
        if (dto == null || dto.getSkuCode() == null || dto.getSkuCode().isBlank()) {
            return InventoryOperationResult.fail("Missing SKU code for stock-in");
        }
        if (dto.getQuantity() == null || dto.getQuantity() <= 0) {
            return InventoryOperationResult.fail("Stock-in quantity must be positive");
        }
        String bizId = stockInBizId(dto.getRmaNo(), dto.getSkuCode());
        // Idempotency by RMA line: a previously SUCCESSFUL stock-in for the same
        // return line must not increase sellable stock a second time. FAILED
        // attempts are intentionally not treated as done so the caller can retry.
        if (hasSuccessfulStockIn(bizId)) {
            return InventoryOperationResult.successDuplicated(bizId, dto.getQuantity());
        }
        InventoryOperationLog log = buildOperationLog("STOCK_IN", dto.getSkuCode(),
            dto.getWarehouseId(), dto.getQuantity(), bizId);
        log.setRemark("RMA stock-in rmaNo=" + dto.getRmaNo() + " rmaId=" + dto.getRmaId());
        try {
            doIncrease(log, dto.getSkuCode(), dto.getWarehouseId(), dto.getQuantity());
            return InventoryOperationResult.success(bizId, dto.getQuantity());
        } catch (Exception e) {
            saveOperationLog(log, null, null, "FAILED", e.getMessage());
            return InventoryOperationResult.fail(e.getMessage());
        }
    }

    /** Business key that makes stock-in idempotent per RMA line. */
    static String stockInBizId(String rmaNo, String skuCode) {
        return "RMA_STOCK_IN:" + rmaNo + ":" + skuCode;
    }

    private boolean hasSuccessfulStockIn(String bizId) {
        return operationLogRepository.findByBizId(bizId).stream()
            .anyMatch(log -> "STOCK_IN".equals(log.getOperationType())
                && "SUCCESS".equals(log.getResult()));
    }

    // ==================== Private Business Methods ====================

    /**
     * 判断重复请求是否与既有预占为同一笔业务。
     * <p>
     * 数量必须一致；SKU 与仓库在既有记录中缺失时视为"未记录"，不构成冲突，
     * 只有在既有记录明确记录了不同的值时才判定为参数冲突。
     * </p>
     */
    private boolean isSameReservation(ReserveInventoryDTO dto, ReservationRecord record) {
        if (!Objects.equals(dto.getQuantity(), record.getQuantity())) {
            return false;
        }
        if (record.getSkuCode() != null && !Objects.equals(dto.getSkuCode(), record.getSkuCode())) {
            return false;
        }
        return record.getWarehouseId() == null
                || Objects.equals(dto.getWarehouseId(), record.getWarehouseId());
    }

    private void doReserve(InventoryOperationLog log, ReserveInventoryDTO dto) {
        var inventory = domainService.findBySkuAndWarehouse(dto.getSkuCode(), dto.getWarehouseId())
            .orElseGet(() -> domainService.create(dto.getSkuCode(), dto.getWarehouseId()));
        Integer qtyBefore = inventory.getAvailableQuantity();
        domainService.reserve(inventory, dto.getQuantity(), dto.getBizId());
        inventoryRepository.save(inventory);
        Integer qtyAfter = inventory.getAvailableQuantity();
        saveReservationRecord(dto);
        saveOperationLog(log, qtyBefore, qtyAfter, "SUCCESS", null);
    }

    private void doConfirm(InventoryOperationLog log, ReservationRecord reservation) {
        var inventory = domainService.findBySkuAndWarehouse(
            reservation.getSkuCode(), reservation.getWarehouseId())
            .orElseThrow(() -> new IllegalStateException("Inventory not found"));
        Integer qtyBefore = inventory.getTotalQuantity();
        domainService.confirm(inventory, reservation.getQuantity());
        inventoryRepository.save(inventory);
        Integer qtyAfter = inventory.getTotalQuantity();
        reservation.setStatus("CONFIRMED");
        reservationRepository.save(reservation);
        populateLogFromReservation(log, reservation);
        saveOperationLog(log, qtyBefore, qtyAfter, "SUCCESS", null);
    }

    private void doCancel(InventoryOperationLog log, ReservationRecord reservation) {
        var inventory = domainService.findBySkuAndWarehouse(
            reservation.getSkuCode(), reservation.getWarehouseId())
            .orElseThrow(() -> new IllegalStateException("Inventory not found"));
        Integer qtyBefore = inventory.getAvailableQuantity();
        domainService.cancel(inventory, reservation.getQuantity());
        inventoryRepository.save(inventory);
        Integer qtyAfter = inventory.getAvailableQuantity();
        reservation.setStatus("CANCELLED");
        reservationRepository.save(reservation);
        populateLogFromReservation(log, reservation);
        log.setQuantity(reservation.getQuantity());
        saveOperationLog(log, qtyBefore, qtyAfter, "SUCCESS", null);
    }

    private void doDecrease(InventoryOperationLog log, String skuCode, Long warehouseId, Integer quantity) {
        var inventory = domainService.findBySkuAndWarehouse(skuCode, warehouseId)
            .orElseThrow(() -> new IllegalStateException("Inventory not found"));
        Integer qtyBefore = inventory.getTotalQuantity();
        domainService.decrease(inventory, quantity);
        inventoryRepository.save(inventory);
        Integer qtyAfter = inventory.getTotalQuantity();
        saveOperationLog(log, qtyBefore, qtyAfter, "SUCCESS", null);
    }

    private void doIncrease(InventoryOperationLog log, String skuCode, Long warehouseId, Integer quantity) {
        var inventory = domainService.findBySkuAndWarehouse(skuCode, warehouseId)
            .orElseGet(() -> domainService.create(skuCode, warehouseId));
        Integer qtyBefore = inventory.getTotalQuantity();
        domainService.increase(inventory, quantity);
        inventoryRepository.save(inventory);
        Integer qtyAfter = inventory.getTotalQuantity();
        saveOperationLog(log, qtyBefore, qtyAfter, "SUCCESS", null);
    }

    // ==================== Private Helper Methods ====================

    private InventoryOperationLog buildOperationLog(String opType, String skuCode,
            Long warehouseId, Integer quantity, String bizId) {
        InventoryOperationLog log = new InventoryOperationLog();
        log.setOperationType(opType);
        log.setSkuCode(skuCode);
        log.setWarehouseId(warehouseId);
        log.setQuantity(quantity);
        log.setBizId(bizId);
        return log;
    }

    private void saveOperationLog(InventoryOperationLog log, Integer qtyBefore,
            Integer qtyAfter, String result, String errorMsg) {
        log.setQuantityBefore(qtyBefore);
        log.setQuantityAfter(qtyAfter);
        log.setResult(result);
        log.setErrorMessage(errorMsg);
        log.setOperatedAt(LocalDateTime.now());
        operationLogRepository.save(log);
    }

    private void saveReservationRecord(ReserveInventoryDTO dto) {
        ReservationRecord record = new ReservationRecord();
        record.setBizId(dto.getBizId());
        record.setSkuCode(dto.getSkuCode());
        record.setWarehouseId(dto.getWarehouseId());
        record.setQuantity(dto.getQuantity());
        record.setStatus("PENDING");
        record.setCreatedAt(LocalDateTime.now());
        record.setUpdatedAt(LocalDateTime.now());
        reservationRepository.save(record);
    }

    private void populateLogFromReservation(InventoryOperationLog log, ReservationRecord reservation) {
        log.setSkuCode(reservation.getSkuCode());
        log.setWarehouseId(reservation.getWarehouseId());
        log.setQuantity(-reservation.getQuantity());
    }

    private InventoryDTO toDTO(Inventory inventory) {
        InventoryDTO dto = new InventoryDTO();
        dto.setId(inventory.getId());
        dto.setSkuCode(inventory.getSkuCode());
        dto.setWarehouseId(inventory.getWarehouseId());
        dto.setTotalQuantity(inventory.getTotalQuantity());
        dto.setAvailableQuantity(inventory.getAvailableQuantity());
        dto.setReservedQuantity(inventory.getReservedQuantity());
        dto.setDefectiveQuantity(inventory.getDefectiveQuantity());
        dto.setUnitCost(inventory.getUnitCost());
        dto.setCreatedAt(inventory.getCreatedAt());
        dto.setUpdatedAt(inventory.getUpdatedAt());
        return dto;
    }
}