package com.metawebthree.dom.infrastructure.rpc;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertNull;

class WarehouseServiceMockClientTest {

    @Test
    void doesNotInventWarehouseDistanceWithoutCoordinates() {
        WarehouseServiceMockClient client = new WarehouseServiceMockClient();

        assertNull(client.getWarehouseDistance("华东", 1L));
        assertNull(client.getWarehouseDistance(null, 1L));
        assertNull(client.getWarehouseDistance("华东", 999L));
    }
}
