package com.metawebthree.digitaltwin.domain.port;

import com.metawebthree.digitaltwin.domain.entity.Device;

public interface DeviceStateSyncPort {
    void sync(Device device);
    void syncByCode(String deviceCode);
}
