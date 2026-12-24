package com.metawebthree.mes.infrastructure.telemetry;

import com.metawebthree.digitaltwin.domain.repository.DeviceRepository;
import com.metawebthree.mes.application.scada.port.DeviceRegistrationPort;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class DeviceRegistrationConfiguration {

    @Bean
    @ConditionalOnBean(DeviceRepository.class)
    public DeviceRegistrationPort digitalTwinDeviceRegistrationPort(DeviceRepository deviceRepository) {
        return new DigitalTwinDeviceRegistrationAdapter(deviceRepository);
    }
}
