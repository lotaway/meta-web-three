package com.metawebthree.mes.infrastructure.persistence.mapper;

import java.time.LocalDateTime;
import java.util.List;

import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;
import org.apache.ibatis.annotations.Update;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.mes.domain.model.OutboxEventDO;

@Mapper
public interface OutboxEventMapper extends BaseMapper<OutboxEventDO> {

    @Select("SELECT * FROM tb_outbox_event "
            + "WHERE aggregate_type IN ('WORK_ORDER', 'TASK', 'EQUIPMENT') AND ((status = 'PENDING' AND (next_attempt_at IS NULL OR next_attempt_at <= #{now})) "
            + "OR (status = 'SENDING' AND updated_at <= #{staleBefore})) "
            + "ORDER BY id ASC LIMIT #{limit}")
    List<OutboxEventDO> findPending(
        @Param("now") LocalDateTime now,
        @Param("staleBefore") LocalDateTime staleBefore,
        @Param("limit") int limit
    );

    @Update("UPDATE tb_outbox_event SET status = 'SENDING', updated_at = #{now} "
            + "WHERE id = #{id} AND aggregate_type IN ('WORK_ORDER', 'TASK', 'EQUIPMENT') AND ((status = 'PENDING' "
            + "AND (next_attempt_at IS NULL OR next_attempt_at <= #{now})) "
            + "OR (status = 'SENDING' AND updated_at <= #{staleBefore}))")
    int claimPending(
        @Param("id") Long id,
        @Param("now") LocalDateTime now,
        @Param("staleBefore") LocalDateTime staleBefore
    );

    @Update("UPDATE tb_outbox_event SET status = 'SENT', updated_at = #{now} "
            + "WHERE id = #{id} AND aggregate_type IN ('WORK_ORDER', 'TASK', 'EQUIPMENT') AND status = 'SENDING'")
    int markSent(@Param("id") Long id, @Param("now") LocalDateTime now);

    @Update("UPDATE tb_outbox_event SET status = #{status}, attempts = COALESCE(attempts, 0) + 1, "
            + "last_error = #{error}, next_attempt_at = #{nextAttemptAt}, updated_at = #{now} "
            + "WHERE id = #{id} AND aggregate_type IN ('WORK_ORDER', 'TASK', 'EQUIPMENT') AND status = 'SENDING'")
    int markAttemptFailed(@Param("id") Long id,
            @Param("status") String status,
            @Param("error") String error,
            @Param("nextAttemptAt") LocalDateTime nextAttemptAt,
            @Param("now") LocalDateTime now);
}
