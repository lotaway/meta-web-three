package com.metawebthree.order.infrastructure.client;

import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.supplychain.generated.rpc.*;
import lombok.extern.slf4j.Slf4j;
import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.stereotype.Component;
import org.springframework.beans.factory.annotation.Value;

import java.util.List;

@Component
@Slf4j
public class InventoryClient {

    @DubboReference(check = false, lazy = true)
    private InventoryService inventoryService;

    @Value("${inventory.default-warehouse-code:WH001}")
    private String defaultWarehouseCode;

    /**
     * Reserve inventory for order
     * @param orderId order ID
     * @param skuIds SKU ID list
     * @param quantities quantity list
     * @param warehouseCode configured warehouse code
     * @param reason reservation reason
     * @return true if success
     */
    public boolean reserveInventory(Long orderId, List<Long> skuIds, List<Integer> quantities, String reason) {
        return reserveInventory(orderId, skuIds, quantities, defaultWarehouseCode, reason);
    }

    public boolean reserveInventory(Long orderId, List<Long> skuIds, List<Integer> quantities, String warehouseCode, String reason) {
        try {
            if (orderId == null || orderId <= 0 || skuIds == null || skuIds.isEmpty()
                    || quantities == null || quantities.size() != skuIds.size()
                    || warehouseCode == null || warehouseCode.isBlank()) {
                log.warn("Invalid batch inventory reservation request - orderId: {}", orderId);
                return false;
            }
            ReserveInventoryBatchRequest.Builder request = ReserveInventoryBatchRequest.newBuilder()
                    .setOrderId(orderId)
                    .setWarehouseCode(warehouseCode);
            for (int i = 0; i < skuIds.size(); i++) {
                Long productId = skuIds.get(i);
                Integer quantity = quantities.get(i);
                if (productId == null || productId <= 0 || quantity == null || quantity <= 0) {
                    log.warn("Invalid inventory reservation line - orderId: {}, line: {}", orderId, i);
                    return false;
                }
                request.addItems(ReserveInventoryItem.newBuilder()
                        .setProductId(productId)
                        .setQuantity(quantity)
                        .build());
            }
            ReserveInventoryBatchResponse response = inventoryService.reserveInventoryBatch(request.build());
            if (response.getSuccess()) {
                log.info("Inventory batch reserved successfully - orderId: {}, lines: {}, reason: {}",
                        orderId, response.getReservedCount(), reason);
                return true;
            }
            log.warn("Inventory batch reservation failed - orderId: {}, message: {}",
                    orderId, response.getMessage());
            return false;
        } catch (Exception e) {
            log.error("Inventory batch reservation exception - orderId: {}", orderId, e);
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to reserve inventory: " + e.getMessage());
        }
    }

    /**
     * Confirm inventory reservation (deduct from reserved)
     * @param orderId order ID
     * @param reason confirmation reason
     * @return true if success
     */
    public boolean confirmInventoryReservation(Long orderId, String reason) {
        try {
            ConfirmInventoryRequest request = ConfirmInventoryRequest.newBuilder()
                    .setOrderId(orderId)
                    .build();

            ConfirmInventoryResponse response = inventoryService.confirmInventory(request);

            if (response.getSuccess()) {
                log.info("Inventory confirmation successful - orderId: {}, reason: {}", orderId, reason);
                return true;
            } else {
                log.warn("Inventory confirmation failed - orderId: {}, message: {}",
                        orderId, response.getMessage());
                return false;
            }
        } catch (Exception e) {
            log.error("Inventory confirmation exception - orderId: {}, error: {}", orderId, e.getMessage());
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to confirm inventory: " + e.getMessage());
        }
    }

    /**
     * Query the available quantity for a product/SKU.
     *
     * @param productId     product (or SKU) identifier used by the inventory service
     * @param warehouseCode warehouse to query; {@code null} uses DEFAULT
     * @return available quantity, or {@code null} when it cannot be determined
     *         (a remote failure or an unresolved item must not be treated as zero stock)
     */
    public Integer getAvailableQuantity(Long productId, String warehouseCode) {
        try {
            GetInventoryResponse response = inventoryService.getInventory(
                    GetInventoryRequest.newBuilder()
                            .setProductId(productId)
                            .setWarehouseCode(warehouseCode != null ? warehouseCode : "")
                            .build());
            if (response.getProductId() == 0) {
                // The inventory service returns an empty response when it cannot resolve
                // the item; report "unknown" instead of a false out-of-stock.
                return null;
            }
            return response.getAvailableQty();
        } catch (Exception e) {
            log.warn("Failed to query inventory - productId: {}, error: {}", productId, e.getMessage());
            return null;
        }
    }

    /**
     * Release inventory by order ID
     * @param orderId order ID
     * @param reason release reason
     * @return true if success
     */
    public boolean releaseInventoryByOrderId(Long orderId, String reason) {
        try {
            ReleaseInventoryByOrderIdRequest request = ReleaseInventoryByOrderIdRequest.newBuilder()
                    .setOrderId(orderId)
                    .setReason(reason)
                    .build();

            ReleaseInventoryByOrderIdResponse response = inventoryService.releaseInventoryByOrderId(request);
            
            if (response.getSuccess()) {
                log.info("Inventory released by order ID successfully - orderId: {}, releasedCount: {}", 
                        orderId, response.getReleasedCount());
                return true;
            } else {
                log.warn("Inventory release by order ID failed - orderId: {}, message: {}", 
                        orderId, response.getMessage());
                return false;
            }
        } catch (Exception e) {
            log.error("Inventory release by order ID exception - orderId: {}, error: {}", orderId, e.getMessage());
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to release inventory: " + e.getMessage());
        }
    }
}