package com.metawebthree.dom.infrastructure.rpc;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.mockito.ArgumentMatchers.anyDouble;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.nullable;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class WarehouseServiceMockClientTest {

    @Test
    void doesNotInventWarehouseDistanceWhenRoutingReturnsNoRoute() {
        RoutingDistanceService routing = mock(RoutingDistanceService.class);
        when(routing.distanceKm(nullable(String.class), anyString(), anyDouble(), anyDouble())).thenReturn(null);
        WarehouseServiceMockClient client = new WarehouseServiceMockClient(routing);

        assertNull(client.getWarehouseDistance("华东", 1L));
        assertNull(client.getWarehouseDistance(null, 1L));
        assertNull(client.getWarehouseDistance("华东", 999L));
    }

    @Test
    void usesRoadRoutingResultForConfiguredWarehouseCoordinates() {
        RoutingDistanceService routing = mock(RoutingDistanceService.class);
        when(routing.distanceKm("华东", "华东", 31.23, 121.47)).thenReturn(18.2);
        WarehouseServiceMockClient client = new WarehouseServiceMockClient(routing);

        assertEquals(18.2, client.getWarehouseDistance("华东", 1L));
    }
}
