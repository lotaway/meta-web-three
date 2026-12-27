package com.metawebthree.mes.infrastructure.mqtt;

import com.metawebthree.mes.domain.entity.scada.DeviceCommand;
import com.metawebthree.mes.domain.service.scada.CommandPublisher;
import jakarta.annotation.PreDestroy;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

/**
 * MQTT-backed {@link CommandPublisher}. Connection is established lazily on
 * first publish instead of at startup, so deployments with MQTT disabled (or
 * no reachable broker) do not open a socket merely by booting the service.
 */
@Slf4j
@Service
public class MqttTelemetryService implements CommandPublisher {

    private final MqttCommandPublisher publisher;
    private volatile boolean connected;

    public MqttTelemetryService(MqttCommandPublisher publisher) {
        this.publisher = publisher;
    }

    @Override
    public boolean enabled() {
        return publisher.isEnabled();
    }

    @Override
    public boolean publish(DeviceCommand command) {
        ensureConnected();
        return publisher.publish(command);
    }

    private synchronized void ensureConnected() {
        if (connected && publisher.isConnected()) return;
        connected = false;
        publisher.disconnect();
        publisher.connect();
        if (!publisher.isConnected()) {
            throw new IllegalStateException("MQTT command publisher did not establish a connection");
        }
        connected = true;
    }

    @PreDestroy
    public void shutdown() {
        publisher.disconnect();
    }
}
