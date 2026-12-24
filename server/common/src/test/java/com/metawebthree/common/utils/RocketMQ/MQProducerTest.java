package com.metawebthree.common.utils.RocketMQ;

import org.apache.rocketmq.client.producer.DefaultMQProducer;
import org.apache.rocketmq.common.message.Message;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;

class MQProducerTest {

    @Test
    void startsOnlyWhenFirstMessageIsSentAndOnlyOnce() throws Exception {
        DefaultMQProducer producer = mock(DefaultMQProducer.class);
        MQProducer mqProducer = new MQProducer(producer);
        ReflectionTestUtils.setField(mqProducer, "namesrv", "127.0.0.1:9876");

        mqProducer.init();

        verify(producer, never()).start();

        mqProducer.send("topic", "payload", null);
        mqProducer.send("topic", "payload-2", null);

        verify(producer, times(1)).start();
        verify(producer, times(2)).send(any(Message.class));
    }

    @Test
    void shutsDownOnlyAfterProducerHasStarted() throws Exception {
        DefaultMQProducer producer = mock(DefaultMQProducer.class);
        MQProducer mqProducer = new MQProducer(producer);

        mqProducer.end();
        verify(producer, never()).shutdown();

        mqProducer.start();
        mqProducer.end();

        verify(producer).shutdown();
    }
}
