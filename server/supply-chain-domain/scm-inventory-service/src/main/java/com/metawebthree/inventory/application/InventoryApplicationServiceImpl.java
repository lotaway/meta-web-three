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
        // Idempotency: reservations are keyed by the caller supplied business id.
        // Re-issuing the same reservation (for example an at-least-once event
        // redelivery) must not consume inventory twice.
        // Additionally, if the same bizId is reused with different SKU, warehouse,
        // or quantity, the request must be rejected rather than silently consuming
        // inventory twice.
        if (dto.getBizId() != null) {
            var existing = reservationRepository.findByBizId(dto.getBizId());
            if (existing.isPresent()) {
                ReservationRecord record = existing.get();
                // Same business key with identical parameters: return the existing
                // result without touching inventory (genuine idempotency).
                if (isSameReservation(dto, record)) {
                    return InventoryOperationResult.success(dto.getBizId(), record.getQuantity());
                }
                // Same bizId but conflicting params: reject to avoid double-booking.
                return InventoryOperationResult.fail(
                    "Reservation " + dto.getBizId() + " already exists with different parameters (sku=" + record.getSkuCode()
                    + ", warehouse=" + record.getWarehouseId() + ", quantity=" + record.getQuantity() + ")");
            }
        }
        InventoryOperationLog operationLog = buildOperationLog("RESERVE", dto.getSkuCode(),
            dto.getWarehouseId(), -dto.getQuantity(), dto.getBizId());
        try {
            doReserve(operationLog, dto);
            return InventoryOperationResult.success(dto.getBizId(), dto.getQuantity());
        } catch (Exception error) {
            TransactionAspectSupport.currentTransactionStatus().setRollbackOnly();
            log.error("Inventory reservation failed: bizId={}, skuCode={}",
                dto.getBizId(), dto.getSkuCode(), error);
            return InventoryOperationResult.fail(error.getMessage());
        }
    }

    @Override
    public InventoryOperationResult confirm(String bizId) {
        InventoryOperationLog log = buildOperationLog("CONFIRM", null, null, null, bizId);
        try {
            var reservation = findReservation(bizId);
            validateReservationStatus(reservation);
            doConfirm(log, reservation);
            return InventoryOperationResult.success(bizId, reservation.getQuantity());
        } catch (Exception e) {
            saveOperationLog(log, null, null, "FAILED", e.getMessage());
            return InventoryOperationResult.fail(e.getMessage());
        }
    }

    @Override
    public InventoryOperationResult cancel(String bizId) {
        InventoryOperationLog log = buildOperationLog("CANCEL", null, null, null, bizId);
        try {
            var reservation = findReservation(bizId);
            validateReservationStatusForCancel(reservation);
            doCancel(log, reservation);
            return InventoryOperationResult.success(bizId, reservation.getQuantity());
        } catch (Exception e) {
            saveOperationLog(log, null, null, "FAILED", e.getMessage());
            return InventoryOperationResult.fail(e.getMessage());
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

    private ReservationRecord findReservation(String bizId) {
        return reservationRepository.findByBizId(bizId)
            .orElseThrow(() -> new IllegalStateException("Reservation not found: " + bizId));
    }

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

    private void validateReservationStatus(ReservationRecord reservation) {
        if ("CONFIRMED".equals(reservation.getStatus())) {
            throw new IllegalStateException("Reservation already confirmed");
        }
        if ("CANCELLED".equals(reservation.getStatus())) {
            throw new IllegalStateException("Reservation already cancelled");
        }
    }

    private void validateReservationStatusForCancel(ReservationRecord reservation) {
        if ("CONFIRMED".equals(reservation.getStatus())) {
            throw new IllegalStateException("Reservation already confirmed, cannot cancel");
        }
        if ("CANCELLED".equals(reservation.getStatus())) {
            throw new IllegalStateException("Reservation already cancelled");
        }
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