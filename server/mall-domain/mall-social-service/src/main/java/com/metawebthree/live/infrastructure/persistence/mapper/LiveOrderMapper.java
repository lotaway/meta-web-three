package com.metawebthree.live.infrastructure.persistence.mapper;

import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Select;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Update;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.live.domain.model.LiveOrder;

@Mapper
public interface LiveOrderMapper extends BaseMapper<LiveOrder> {

    @Update("UPDATE tb_live_order SET status = 3 WHERE id = #{orderId} AND user_id = #{userId} AND status = 1")
    int claimCancellation(@Param("orderId") Long orderId, @Param("userId") Long userId);

    @Select("SELECT COUNT(*) FROM tb_live_order WHERE status = 3 AND compensation_attempts >= #{threshold}")
    long countPendingCancellations(@Param("threshold") int threshold);

    @Update("UPDATE tb_live_order SET status = 4 WHERE id = #{orderId} AND status = 3")
    int claimPendingCancellation(@Param("orderId") Long orderId);
}
