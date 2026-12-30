package com.metawebthree.user.domain.model;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableName;
import com.metawebthree.common.DO.BaseDO;
import com.metawebthree.common.security.EncryptField;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

@Data
@SuperBuilder
@NoArgsConstructor
@AllArgsConstructor
@TableName("tb_user")
public class UserDO extends BaseDO {
    @TableId(type = IdType.ASSIGN_ID)
    private Long id;
    private String username;
    private String nickname;
    private String avatar;
    @EncryptField
    private String email;
    @EncryptField
    @TableField("phone")
    private String telephone;
    private String emailLookupHash;
    private String phoneLookupHash;
    private String password;
    private Long typeId;
    private Integer integration;
    private Integer growth;
    private Long memberLevelId;
    private Integer status;
}
