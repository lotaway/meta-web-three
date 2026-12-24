package com.metawebthree.mes.application.scada.port;

public interface DeviceRegistrationPort {
    void ensureRegistered(String equipmentCode, String topic);
}
