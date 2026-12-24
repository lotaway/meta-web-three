package com.metawebthree.dom.infrastructure.rpc;

import com.metawebthree.dom.domain.service.InventoryServiceClient;
import com.metawebthree.inventory.application.InventoryApplicationService;
import com.metawebthree.inventory.application.dto.InventoryDTO;
import org.springframework.context.annotation.Profile;
import org.springframework.stereotype.Service;

@Service
@Profile("!dev")
public class InventoryServiceLocalClient implements InventoryServiceClient {

    private final InventoryApplicationService inventoryApplicationService;

    public InventoryServiceLocalClient(InventoryApplicationService inventoryApplicationService) {
        this.inventoryApplicationService = inventoryApplicationService;
    }

    @Override
    public Integer checkInventory(String skuCode, Long warehouseId) {
        InventoryDTO inventory = inventoryApplicationService.queryBySku(skuCode, warehouseId);
        return inventory != null && inventory.getAvailableQuantity() != null
                ? inventory.getAvailableQuantity()
                : 0;
    }
}
