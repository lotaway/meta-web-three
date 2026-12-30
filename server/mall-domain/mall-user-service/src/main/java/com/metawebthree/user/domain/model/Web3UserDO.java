package com.metawebthree.user.domain.model;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@AllArgsConstructor
@NoArgsConstructor
@TableName("tb_web3_user")
public class Web3UserDO {
    @TableId(type = IdType.ASSIGN_ID)
    private Long id;
    private Long userId;
    private String walletAddress;
    private Integer chainId;
    private String chainType;
}
