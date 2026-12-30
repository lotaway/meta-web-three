package com.metawebthree.user.infrastructure.persistence.mapper;
import com.metawebthree.user.domain.model.*;

import com.github.yulichang.base.MPJBaseMapper;
import com.metawebthree.user.domain.model.tb_userDO;
import com.metawebthree.user.application.dto.tb_userDTO;

import org.apache.ibatis.annotations.*;


@Mapper
public interface tb_userMapper extends MPJBaseMapper<tb_userDO> {
    @Options(keyProperty = "id", useGeneratedKeys = true)
    @Insert("insert into tb_user(email,password,type_id) values(#{email},#{password},#{typeId})")
    int createtb_user(tb_userDO userDO);

    @Select("select tb_user.*, tb_user_role_mapping.user_role_id, tb_web3_user.wallet_address from tb_user, tb_user_role_mapping, tb_web3_user where (tb_user.email = #{email} or tb_user.email = #{encryptedEmail}) and tb_user.id = tb_user_role_mapping.user_id and tb_user_role_mapping.user_role_id = #{userRoleId} and tb_user.id = tb_web3_user.user_id group by tb_user.id")
    tb_userDTO findByEmailAndTypeId(@Param("email") String email, @Param("encryptedEmail") String encryptedEmail, @Param("userRoleId") Long userRoleId);

    @Select("select tb_user.*, tb_web3_user.wallet_address from tb_user, tb_web3_user where tb_web3_user.user_id = tb_user.id and lower(tb_web3_user.wallet_address) = lower(#{walletAddress}) group by tb_user.id")
    tb_userDTO findByWalletAddress(@Param("walletAddress") String walletAddress);

    @Select("select tb_user.*, tb_web3_user.wallet_address from tb_user, tb_web3_user where tb_user.id = #{id} and tb_web3_user.user_id = tb_user.id")
    tb_userDTO findByIdWithWallet(@Param("id") Long id);

    @Select("select * from tb_user where email in (#{email}, #{encryptedEmail}) or phone in (#{telephone}, #{encryptedTelephone}) or id in (select user_id from tb_web3_user where wallet_address = #{walletAddress}) limit 1")
    tb_userDO selectByTelephone(@Param("email") String email, @Param("encryptedEmail") String encryptedEmail, @Param("telephone") String telephone, @Param("encryptedTelephone") String encryptedTelephone, @Param("walletAddress") String walletAddress);

    @Update("update tb_user set integration = integration + #{delta} where id = #{userId}")
    int updateIntegration(@Param("userId") Long userId, @Param("delta") Integer delta);

    @Select("select integration from tb_user where id = #{userId}")
    Integer getIntegration(@Param("userId") Long userId);
    
    @Update("update tb_user set growth = growth + #{delta} where id = #{userId}")
    int updateGrowth(@Param("userId") Long userId, @Param("delta") Integer delta);
    
    @Select("select growth from tb_user where id = #{userId}")
    Integer getGrowth(@Param("userId") Long userId);
    
    @Update("update tb_user set member_level_id = #{memberLevelId} where id = #{userId}")
    int updateMemberLevelId(@Param("userId") Long userId, @Param("memberLevelId") Long memberLevelId);
    
    @Select("select member_level_id from tb_user where id = #{userId}")
    Long getMemberLevelId(@Param("userId") Long userId);
    
    @Select("select phone from tb_user where id = #{userId}")
    String selectTelephoneBytb_userId(@Param("userId") Long userId);
}
