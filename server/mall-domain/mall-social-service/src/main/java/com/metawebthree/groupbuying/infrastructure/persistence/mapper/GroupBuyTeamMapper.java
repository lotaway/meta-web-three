package com.metawebthree.groupbuying.infrastructure.persistence.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.groupbuying.domain.model.GroupBuyTeamDO;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Update;

@Mapper
public interface GroupBuyTeamMapper extends BaseMapper<GroupBuyTeamDO> {

    @Update("UPDATE tb_group_buy_team SET status = 'EXPIRING' WHERE id = #{teamId} AND status = 'PENDING' AND expire_time <= #{now}")
    int claimExpiry(@Param("teamId") Long teamId, @Param("now") java.sql.Timestamp now);
}