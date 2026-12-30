package com.metawebthree.dom.infrastructure.rpc;

import com.metawebthree.dom.domain.service.WarehouseInfo;
import com.metawebthree.dom.domain.service.WarehouseServiceClient;
import com.metawebthree.warehouse.application.WarehouseApplicationService;
import com.metawebthree.warehouse.application.dto.WarehouseDTO;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Profile;
import org.springframework.stereotype.Service;

@Service
@ConditionalOnProperty(name = "dom.rpc.real-clients-enabled", havingValue = "true", matchIfMissing = true)
@Profile("!dev")
public class WarehouseServiceLocalClient implements WarehouseServiceClient {

    private final WarehouseApplicationService warehouseApplicationService;
    private final RoutingDistanceService routingDistanceService;

    public WarehouseServiceLocalClient(
            WarehouseApplicationService warehouseApplicationService,
            RoutingDistanceService routingDistanceService) {
        this.warehouseApplicationService = warehouseApplicationService;
        this.routingDistanceService = routingDistanceService;
    }

    @Override
    public WarehouseInfo getWarehouse(Long warehouseId) {
        WarehouseDTO warehouse = warehouseApplicationService.queryWarehouse(warehouseId);
        if (warehouse == null) return null;
        return new WarehouseInfo(
                warehouse.getId(),
                warehouse.getWarehouseName(),
                String.join(" ", java.util.stream.Stream.of(warehouse.getProvince(), warehouse.getCity(), warehouse.getDistrict(), warehouse.getAddress())
                        .filter(value -> value != null && !value.isBlank()).toList()),
                warehouse.getLatitude(),
                warehouse.getLongitude()
        );
    }

    @Override
    public Double getWarehouseDistance(String fromRegion, Long warehouseId) {
        return getWarehouseDistance(fromRegion, null, null, warehouseId);
    }

    @Override
    public Double getWarehouseDistance(String fromRegion, Double latitude, Double longitude, Long warehouseId) {
        WarehouseInfo warehouse = getWarehouse(warehouseId);
        if (warehouse == null) return null;
        return routingDistanceService.distanceKm(
                fromRegion,
                latitude,
                longitude,
                warehouse.getRegion(),
                warehouse.getLatitude(),
                warehouse.getLongitude());
    }
}
