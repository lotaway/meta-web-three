package com.metawebthree.user.application.dto;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.metawebthree.common.utils.UserRole;
import com.metawebthree.common.security.EncryptField;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class UserDTO {
    private Long id;
    private String username;
    private String nickname;
    private String avatar;
    @EncryptField
    private String email;
    @JsonIgnore
    private String password;
    private UserRole userRoleId;
    private String walletAddress;
    private Long typeId;
}
