package com.metawebthree.socialcommerce.domain.model;

import java.math.BigDecimal;
import java.sql.Timestamp;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@TableName("tb_share_reward_settlement")
public class ShareRewardSettlementDO {
    @TableId(type = IdType.INPUT)
    private Long id;
    private Long shareRecordId;
    private Long orderId;
    private Long buyerId;
    private Long sharerId;
    private BigDecimal rewardAmount;
    private Timestamp createdAt;
}
