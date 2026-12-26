package com.metawebthree.user.infrastructure.persistence.mapper;
import com.metawebthree.user.domain.model.*;

import com.github.yulichang.base.MPJBaseMapper;
import com.metawebthree.user.domain.model.UserDO;
import com.metawebthree.user.application.dto.UserDTO;

import org.apache.ibatis.annotations.*;

import java.util.ArrayList;

@Mapper
public interface UserMapper extends MPJBaseMapper<UserDO> {
    ArrayList<UserDO> getUserList(int pageSize, int offset, UserDO userPojo);

    @Options(keyProperty = "id", useGeneratedKeys = true)
    @Insert("insert into User(email,password,type_id) values(#{email},#{password},#{typeId})")
    int createUser(UserDO userDO);

    @Options(keyProperty = "id", useGeneratedKeys = true)

    void updateUser(UserDO userDO);

    boolean deleteUser(Long id);

    void deleteUsers(Long[] ids);

    @Select("select User.*, User_Role_Mapping.user_role_id, Web3_User.wallet_address from User, User_Role_Mapping, Web3_User where (User.email = #{email} or User.email = #{encryptedEmail}) and User.id = User_Role_Mapping.user_id and User_Role_Mapping.user_role_id = #{userRoleId} and User.id = Web3_User.user_id group by User.id")
    UserDTO findByEmailAndTypeId(@Param("email") String email, @Param("encryptedEmail") String encryptedEmail, @Param("userRoleId") Long userRoleId);

    @Select("select User.*, Web3_User.wallet_address from User, Web3_User where Web3_User.user_id = User.id and Web3_User.wallet_address = #{walletAddress} group by User.id")
    UserDTO findByWalletAddress(@Param("walletAddress") String walletAddress);

    @Select("select User.*, Web3_User.wallet_address from User, Web3_User where User.id = #{id} and Web3_User.user_id = User.id")
    UserDTO findByIdWithWallet(@Param("id") Long id);

    @Select("select * from User where email in (#{email}, #{encryptedEmail}) or telephone in (#{telephone}, #{encryptedTelephone}) or id in (select user_id from Web3_User where wallet_address = #{walletAddress}) limit 1")
    UserDO selectByTelephone(@Param("email") String email, @Param("encryptedEmail") String encryptedEmail, @Param("telephone") String telephone, @Param("encryptedTelephone") String encryptedTelephone, @Param("walletAddress") String walletAddress);

    @Update("update User set integration = integration + #{delta} where id = #{userId}")
    int updateIntegration(@Param("userId") Long userId, @Param("delta") Integer delta);

    @Select("select integration from User where id = #{userId}")
    Integer getIntegration(@Param("userId") Long userId);
    
    @Update("update User set growth = growth + #{delta} where id = #{userId}")
    int updateGrowth(@Param("userId") Long userId, @Param("delta") Integer delta);
    
    @Select("select growth from User where id = #{userId}")
    Integer getGrowth(@Param("userId") Long userId);
    
    @Update("update User set member_level_id = #{memberLevelId} where id = #{userId}")
    int updateMemberLevelId(@Param("userId") Long userId, @Param("memberLevelId") Long memberLevelId);
    
    @Select("select member_level_id from User where id = #{userId}")
    Long getMemberLevelId(@Param("userId") Long userId);
    
    @Select("select telephone from User where id = #{userId}")
    String selectTelephoneByUserId(@Param("userId") Long userId);
}
