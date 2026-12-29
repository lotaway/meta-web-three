package com.metawebthree.common.autoconfigure;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;

@Data
@ConfigurationProperties(prefix = "meta.common.storage")
public class CommonStorageProperties {

    private final Capability database = new Capability();
    private final Capability redis = new Capability();
    private final Capability elasticsearch = new Capability();
    private final RocketMqCapability rocketmq = new RocketMqCapability();
    private final Capability kafka = new Capability();
    private final Capability object = new Capability();

    @Data
    public static class Capability {
        private boolean enabled;
    }

    @Data
    public static class RocketMqCapability extends Capability {
        private final Capability producer = new Capability();
        private final Capability consumer = new Capability();
    }
}
