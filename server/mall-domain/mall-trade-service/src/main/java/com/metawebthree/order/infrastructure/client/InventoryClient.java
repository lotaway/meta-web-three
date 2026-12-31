package com.metawebthree.order.infrastructure.client;

import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.supplychain.generated.rpc.*;
import lombok.extern.slf4j.Slf4j;
import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.stereotype.Component;

import java.util.List;

@Component
@Slf4j
public class InventoryClient {

    @DubboReference(check = false, lazy = true)
    private InventoryService inventoryService;

    /**
     * Reserve inventory for order
     * @param orderId order ID
     * @param skuIds SKU ID list
     * @param quantities quantity list
     * @param reason reservation reason
     * @return true if success
     */
    public boolean reserveInventory(Long orderId, List<Long> skuIds, List<Integer> quantities, String warehouseCode, String reason) {
        try {
            if (skuIds == null || skuIds.isEmpty()
                    || quantities == null || quantities.size() != skuIds.size()) {
                log.warn("Cannot reserve inventory without matching SKU quantities - orderId: {}", orderId);
                return false;
            }
            if (warehouseCode == null || warehouseCode.isBlank()) {
                log.warn("Cannot reserve inventory without a warehouse code - orderId: {}", orderId);
                return false;
            }
            if (skuIds.size() != 1) {
                log.warn("Multi-line inventory reservation is not supported by the current RPC contract - orderId: {}, lines: {}",
                        orderId, skuIds.size());
                return false;
            }

            Long productId = skuIds.get(0);
            Integer quantity = quantities.get(0);
            if (productId == null || productId <= 0 || quantity == null || quantity <= 0) {
                log.warn("Invalid inventory reservation line - orderId: {}", orderId);
                return false;
            }

            ReserveInventoryRequest request = ReserveInventoryRequest.newBuilder()
                    .setOrderId(orderId)
                    .setProductId(productId)
                    .setWarehouseCode(warehouseCode)
                    .setQuantity(quantity)
                    .build();

            ReserveInventoryResponse response = inventoryService.reserveInventory(request);
            
            if (response.getSuccess()) {
                log.info("Inventory reserved successfully - orderId: {}, reservationId: {}", 
                        orderId, response.getReservationId());
                return true;
            } else {
                log.warn("Inventory reservation failed - orderId: {}, message: {}", 
                        orderId, response.getMessage());
                return false;
            }
        } catch (Exception e) {
            log.error("Inventory reservation exception - orderId: {}, error: {}", orderId, e.getMessage());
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