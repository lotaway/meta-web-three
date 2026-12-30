package com.metawebthree.dom.infrastructure.rpc;

import com.metawebthree.dom.domain.service.WarehouseInfo;
import com.metawebthree.dom.domain.service.WarehouseServiceClient;
import org.springframework.context.annotation.Profile;
import org.springframework.stereotype.Service;
import java.util.HashMap;
import java.util.Map;

@Service
@Profile("dev")
public class WarehouseServiceMockClient implements WarehouseServiceClient {

    private final Map<Long, WarehouseInfo> warehouseMap;
    private final RoutingDistanceService routingDistanceService;

    public WarehouseServiceMockClient(RoutingDistanceService routingDistanceService) {
        this.routingDistanceService = routingDistanceService;
        warehouseMap = new HashMap<>();
        warehouseMap.put(1L, new WarehouseInfo(1L, "East China Warehouse", "华东", 31.23, 121.47));
        warehouseMap.put(2L, new WarehouseInfo(2L, "North China Warehouse", "华北", 39.90, 116.40));
        warehouseMap.put(3L, new WarehouseInfo(3L, "South China Warehouse", "华南", 23.13, 113.26));
    }

    @Override
    public WarehouseInfo getWarehouse(Long warehouseId) {
        return warehouseMap.get(warehouseId);
    }

    @Override
    public Double getWarehouseDistance(String fromRegion, Long warehouseId) {
        WarehouseInfo warehouse = getWarehouse(warehouseId);
        if (warehouse == null) return null;
        return routingDistanceService.distanceKm(
                fromRegion, warehouse.getRegion(), warehouse.getLatitude(), warehouse.getLongitude());
    }

    @Override
    public Double getWarehouseDistance(String fromRegion, Double latitude, Double longitude, Long warehouseId) {
        WarehouseInfo warehouse = getWarehouse(warehouseId);
        if (warehouse == null) return null;
        return routingDistanceService.distanceKm(
                fromRegion, latitude, longitude, warehouse.getRegion(),
                warehouse.getLatitude(), warehouse.getLongitude());
    }
}
