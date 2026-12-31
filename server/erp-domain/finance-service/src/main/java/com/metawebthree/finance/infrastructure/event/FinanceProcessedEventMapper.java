package com.metawebthree.finance.infrastructure.event;

import org.apache.ibatis.annotations.Insert;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;

@Mapper
public interface FinanceProcessedEventMapper {

    @Insert("""
        INSERT INTO finance_processed_event(event_id, consumer_group, topic, processed_at)
        VALUES(#{eventId}, #{consumerGroup}, #{topic}, CURRENT_TIMESTAMP)
        ON CONFLICT (event_id, consumer_group) DO NOTHING
        """)
    int insertIfAbsent(@Param("eventId") String eventId,
                       @Param("consumerGroup") String consumerGroup,
                       @Param("topic") String topic);
}
