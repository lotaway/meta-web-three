package com.metawebthree.production.domain.event;

public enum ProductionEventType {
    ORDER_CREATED,
    ORDER_SCHEDULED,
    PRODUCTION_STARTED,
    PRODUCTION_PAUSED,
    PRODUCTION_RESUMED,
    PRODUCTION_COMPLETED,
    ORDER_CANCELLED,
    STATION_CREATED,
    ORDER_ASSIGNED_TO_STATION
}
