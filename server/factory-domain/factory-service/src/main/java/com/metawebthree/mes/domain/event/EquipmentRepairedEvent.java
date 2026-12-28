package com.metawebthree.mes.domain.event;

public class EquipmentRepairedEvent extends MesEvent {
    private final Long equipmentId;

    public EquipmentRepairedEvent(Long equipmentId) {
        this(equipmentId, java.util.UUID.randomUUID().toString());
    }

    public EquipmentRepairedEvent(Long equipmentId, String eventId) {
        super(MesEventType.EQUIPMENT_REPAIRED, eventId);
        this.equipmentId = equipmentId;
    }

    public Long getEquipmentId() {
        return equipmentId;
    }
}
