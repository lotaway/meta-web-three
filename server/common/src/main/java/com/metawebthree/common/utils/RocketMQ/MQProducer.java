package com.metawebthree.common.utils.RocketMQ;

import org.apache.rocketmq.client.exception.MQBrokerException;
import org.apache.rocketmq.client.exception.MQClientException;
import org.apache.rocketmq.client.producer.DefaultMQProducer;
import org.apache.rocketmq.client.producer.SendCallback;
import org.apache.rocketmq.client.producer.SendResult;
import org.apache.rocketmq.common.message.Message;
import org.apache.rocketmq.remoting.exception.RemotingException;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import lombok.extern.slf4j.Slf4j;

import org.springframework.lang.Nullable;
import java.nio.charset.StandardCharsets;

@Slf4j
@ConditionalOnProperty(prefix = "meta.common.storage.rocketmq", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.storage.rocketmq.producer", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(MQProducer.class)
public class MQProducer {

    private final DefaultMQProducer producer;
    private volatile boolean started;

    @Value("${rocketmq.client.namesrv}")
    public String namesrv;

    MQProducer() {
        this(new DefaultMQProducer("MQProducer"));
    }

    MQProducer(DefaultMQProducer producer) {
        this.producer = producer;
    }

    @PostConstruct
    public void init() {
        producer.setNamesrvAddr(namesrv);
    }

    public synchronized void start() throws MQClientException {
        if (started) return;
        producer.start();
        started = true;
    }

    public void test() throws MQClientException, MQBrokerException, RemotingException, InterruptedException {
        SendResult sendResult = send("TestTopic", "Hello, this is a test message", "test,debug");
        log.info("MQProducer Send test result: {}", sendResult);
    }

    public SendResult send(String topic) throws MQBrokerException, RemotingException, InterruptedException, MQClientException {
        return send(topic, "", null);
    }

    public SendResult send(String topic, String content) throws MQBrokerException, RemotingException, InterruptedException, MQClientException {
        return send(topic, content, null);
    }

    public SendResult send(String topic, String content, @Nullable String tags) throws MQBrokerException, RemotingException, InterruptedException, MQClientException {
        start();
        Message message = new Message(topic, tags, content.getBytes(StandardCharsets.UTF_8));
        return producer.send(message);
    }

    public void send(String topic, String content, @Nullable String tags, @Nullable SendCallback sendCallback) throws RemotingException, InterruptedException, MQClientException {
        start();
        Message message = new Message(topic, tags, content.getBytes(StandardCharsets.UTF_8));
        if (sendCallback == null) {
            sendCallback = new SendCallback() {
                @Override
                public void onSuccess(SendResult sendResult) {
                    log.info("Success result: {}", sendResult);
                }

                @Override
                public void onException(Throwable throwable) {
                    log.error("Error occurred: ", throwable);
                }
            };
        }
        producer.send(message, sendCallback);
    }

    @PreDestroy
    public synchronized void end() {
        if (started) producer.shutdown();
    }
}
