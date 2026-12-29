package com.metawebthree.wallet.infrastructure.persistence.repository;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.wallet.domain.entity.WalletTransaction;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

import java.util.List;

@Mapper
public interface WalletTransactionMapper extends BaseMapper<WalletTransaction> {
    @Select("SELECT * FROM tb_wallet_transaction WHERE wallet_id = #{walletId} ORDER BY created_at DESC, id DESC LIMIT #{limit} OFFSET #{offset}")
    List<WalletTransaction> findByWalletId(@Param("walletId") Long walletId,
                                           @Param("limit") int limit,
                                           @Param("offset") long offset);

    @Select("SELECT COUNT(*) FROM tb_wallet_transaction WHERE wallet_id = #{walletId}")
    long countByWalletId(@Param("walletId") Long walletId);
}