package com.metawebthree.mes.domain.event;

public class EquipmentBreakdownEvent extends MesEvent {
    private final Long equipmentId;

    public EquipmentBreakdownEvent(Long equipmentId) {
        this(equipmentId, java.util.UUID.randomUUID().toString());
    }

    public EquipmentBreakdownEvent(Long equipmentId, String eventId) {
        super(MesEventType.EQUIPMENT_BREAKDOWN, eventId);
        this.equipmentId = equipmentId;
    }

    public Long getEquipmentId() {
        return equipmentId;
    }
}
