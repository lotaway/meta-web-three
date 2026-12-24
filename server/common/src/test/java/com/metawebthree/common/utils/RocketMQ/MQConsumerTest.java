package com.metawebthree.common.utils.RocketMQ;

import org.apache.rocketmq.client.consumer.DefaultMQPushConsumer;
import org.apache.rocketmq.client.consumer.listener.MessageListener;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;

class MQConsumerTest {

    @Test
    void connectsOnlyAfterExplicitStartAndShutsDownAtDestroy() throws Exception {
        DefaultMQPushConsumer consumer = mock(DefaultMQPushConsumer.class);
        MQConsumer mqConsumer = new MQConsumer(consumer);
        MessageListener listener = mock(MessageListener.class);
        ReflectionTestUtils.setField(mqConsumer, "namesrv", "127.0.0.1:9876");

        mqConsumer.init();

        verify(consumer, never()).start();

        mqConsumer.start("topic", listener, null);

        verify(consumer).subscribe("topic", "*");
        verify(consumer).setMessageListener(listener);
        verify(consumer).start();

        mqConsumer.end();

        verify(consumer).shutdown();
    }

    @Test
    void doesNotShutdownConsumerThatWasNeverStarted() {
        DefaultMQPushConsumer consumer = mock(DefaultMQPushConsumer.class);
        MQConsumer mqConsumer = new MQConsumer(consumer);

        mqConsumer.end();

        verify(consumer, never()).shutdown();
    }
}
