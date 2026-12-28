package com.metawebthree.wallet.infrastructure.persistence.repository;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.baomidou.mybatisplus.core.metadata.IPage;
import com.metawebthree.wallet.domain.entity.Wallet;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

import java.math.BigDecimal;
import java.util.List;
import java.util.Map;
import java.util.Optional;

@Mapper
public interface WalletMapper extends BaseMapper<Wallet> {

    @Select("SELECT * FROM tb_wallet WHERE user_id = #{userId} AND chain_type = #{chainType} LIMIT 1")
    Optional<Wallet> findByUserIdAndChainType(@Param("userId") String userId, @Param("chainType") String chainType);

    @Select("SELECT * FROM tb_wallet WHERE user_id = #{userId}")
    List<Wallet> findByUserId(@Param("userId") String userId);

    @Select({
        "<script>",
        "SELECT * FROM tb_wallet WHERE 1 = 1",
        "<if test='userId != null and userId.trim() != \"\">'",
        "AND user_id ILIKE CONCAT('%', #{userId}, '%')",
        "</if>",
        "<if test='chainType != null and chainType.trim() != \"\">'",
        "AND UPPER(chain_type) = UPPER(#{chainType})",
        "</if>",
        "<if test='status != null and status.trim() != \"\">'",
        "AND UPPER(status) = UPPER(#{status})",
        "</if>",
        "ORDER BY created_at DESC",
        "</script>"
    })
    IPage<Wallet> selectPage(
        IPage<Wallet> page,
        @Param("userId") String userId,
        @Param("chainType") String chainType,
        @Param("status") String status
    );

    @Select("SELECT COUNT(*) FROM tb_wallet")
    long countAll();

    @Select("SELECT COUNT(*) FROM tb_wallet WHERE UPPER(status) = 'ACTIVE'")
    long countActive();

    @Select("SELECT COUNT(*) FROM tb_wallet WHERE UPPER(status) = 'FROZEN'")
    long countFrozen();

    @Select("SELECT COALESCE(SUM(balance), 0) FROM tb_wallet")
    BigDecimal sumBalance();

    @Select("SELECT COALESCE(chain_type, 'UNKNOWN') AS \"chainType\", COUNT(*) AS \"count\" FROM tb_wallet GROUP BY chain_type")
    List<Map<String, Object>> countByChainType();
}
