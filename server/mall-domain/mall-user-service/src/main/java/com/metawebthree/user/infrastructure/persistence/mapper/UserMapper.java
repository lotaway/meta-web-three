package com.metawebthree.user.infrastructure.persistence.mapper;

import com.github.yulichang.base.MPJBaseMapper;
import com.metawebthree.user.application.dto.UserDTO;
import com.metawebthree.user.domain.model.UserDO;
import org.apache.ibatis.annotations.Insert;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Options;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;
import org.apache.ibatis.annotations.Update;

@Mapper
public interface UserMapper extends MPJBaseMapper<UserDO> {
    @Options(keyProperty = "id", useGeneratedKeys = true)
    @Insert("insert into tb_user(id,username,email,password,type_id) values(#{id},#{username},#{email},#{password},#{typeId})")
    int createUser(UserDO userDO);

    @Select("select u.*, u.phone as telephone, r.user_role_id, w.wallet_address from tb_user u join tb_user_role_mapping r on r.user_id = u.id left join tb_web3_user w on w.user_id = u.id where (u.email_lookup_hash = #{emailLookupHash} or u.email = #{encryptedEmail} or u.email = #{email}) and r.user_role_id = #{userRoleId}")
    UserDTO findByEmailAndTypeId(@Param("email") String email, @Param("encryptedEmail") String encryptedEmail, @Param("emailLookupHash") String emailLookupHash, @Param("userRoleId") Long userRoleId);

    @Select("select u.*, u.phone as telephone, w.wallet_address from tb_user u join tb_web3_user w on w.user_id = u.id where lower(w.wallet_address) = lower(#{walletAddress})")
    UserDTO findByWalletAddress(@Param("walletAddress") String walletAddress);

    @Select("select u.*, u.phone as telephone, w.wallet_address from tb_user u left join tb_web3_user w on w.user_id = u.id where u.id = #{id}")
    UserDTO findByIdWithWallet(@Param("id") Long id);

    @Select("select * from tb_user where email_lookup_hash = #{emailLookupHash} or phone_lookup_hash = #{phoneLookupHash} or email in (#{email}, #{encryptedEmail}) or phone in (#{telephone}, #{encryptedTelephone}) or id in (select user_id from tb_web3_user where wallet_address = #{walletAddress}) limit 1")
    UserDO selectByTelephone(@Param("email") String email, @Param("encryptedEmail") String encryptedEmail, @Param("telephone") String telephone, @Param("encryptedTelephone") String encryptedTelephone, @Param("emailLookupHash") String emailLookupHash, @Param("phoneLookupHash") String phoneLookupHash, @Param("walletAddress") String walletAddress);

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
    String selectTelephoneByUserId(@Param("userId") Long userId);
}
