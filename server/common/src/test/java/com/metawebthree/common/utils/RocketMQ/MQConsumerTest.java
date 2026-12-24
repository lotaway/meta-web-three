package com.metawebthree.common.utils.RocketMQ;

import org.apache.rocketmq.client.consumer.DefaultMQPushConsumer;
import org.apache.rocketmq.client.consumer.listener.MessageListener;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;

class MQConsumerTest {

    @Test
    void startsOnlyWhenExplicitlyRequestedAndOnlyOnce() throws Exception {
        DefaultMQPushConsumer consumer = mock(DefaultMQPushConsumer.class);
        MQConsumer mqConsumer = new MQConsumer(consumer);
        ReflectionTestUtils.setField(mqConsumer, "namesrv", "127.0.0.1:9876");
        MessageListener listener = mock(MessageListener.class);

        mqConsumer.init();

        verify(consumer, never()).start();

        mqConsumer.start("topic-a", listener, null);
        mqConsumer.start("topic-b", listener, "tag-a");

        verify(consumer, times(1)).start();
        verify(consumer).subscribe("topic-a", "*");
        verify(consumer).subscribe("topic-b", "tag-a");
    }

    @Test
    void shutsDownOnlyAfterConsumerHasStarted() throws Exception {
        DefaultMQPushConsumer consumer = mock(DefaultMQPushConsumer.class);
        MQConsumer mqConsumer = new MQConsumer(consumer);

        mqConsumer.end();
        verify(consumer, never()).shutdown();

        mqConsumer.start("topic", mock(MessageListener.class), null);
        mqConsumer.end();

        verify(consumer).shutdown();
    }
}
