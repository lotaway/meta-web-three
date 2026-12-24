package com.metawebthree.common.utils.RocketMQ;

import org.apache.rocketmq.client.consumer.DefaultMQPushConsumer;
import org.apache.rocketmq.client.consumer.listener.ConsumeConcurrentlyContext;
import org.apache.rocketmq.client.consumer.listener.ConsumeConcurrentlyStatus;
import org.apache.rocketmq.client.consumer.listener.MessageListener;
import org.apache.rocketmq.client.consumer.listener.MessageListenerConcurrently;
import org.apache.rocketmq.client.exception.MQClientException;
import org.apache.rocketmq.common.message.MessageExt;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import lombok.extern.slf4j.Slf4j;

import javax.annotation.Nullable;
import java.util.Arrays;
import java.util.List;

@Slf4j
@ConditionalOnProperty(prefix = "meta.common.storage.rocketmq", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.storage.rocketmq.consumer", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(MQConsumer.class)
public class MQConsumer {
    private final DefaultMQPushConsumer consumer;
    private volatile boolean started;
    
    @Value("${rocketmq.client.namesrv:未配置}")
    private String namesrv;
    
    @Value("${rocketmq.client.appliaction-topic:未配置}")
    private String applicationTopic;
    
    public MQConsumer() {
        this(new DefaultMQPushConsumer("MQConsumer"));
    }

    MQConsumer(DefaultMQPushConsumer consumer) {
        this.consumer = consumer;
    }

    @PostConstruct
    public void init() {
        consumer.setNamesrvAddr(namesrv);
        log.info("RocketMQ Nameserver: " + namesrv);
        log.info("RocketMQ Common application config: " + applicationTopic);
    }

    public synchronized void start(String topic, MessageListener messageListener, @Nullable String subExpression) throws MQClientException {
        consumer.subscribe(topic, subExpression == null ? "*" : subExpression);
        consumer.setMessageListener(messageListener);
        if (started) return;
        consumer.start();
        started = true;
    }

    @PreDestroy
    public synchronized void end() {
        if (started) consumer.shutdown();
    }
}
