package com.metawebthree.dom.domain.service;

public interface WarehouseServiceClient {

    WarehouseInfo getWarehouse(Long warehouseId);

    Double getWarehouseDistance(String fromRegion, Long warehouseId);

    default Double getWarehouseDistance(String fromRegion, Double latitude, Double longitude, Long warehouseId) {
        return getWarehouseDistance(fromRegion, warehouseId);
    }
}
