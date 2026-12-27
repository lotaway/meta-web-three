package com.metawebthree.mes.domain.service.scada;

import com.metawebthree.mes.domain.entity.scada.DeviceCommand;

/**
 * Outbound port for dispatching a registered device command to the field.
 * Implementations live in the infrastructure layer; the domain only decides
 * the resulting command status from the publish outcome.
 */
public interface CommandPublisher {

    /** Whether a live transport is configured. When false the command stays registered (PENDING) only. */
    boolean enabled();

    /** Publishes the command. Returns true only when the transport accepted it. */
    boolean publish(DeviceCommand command);
}
