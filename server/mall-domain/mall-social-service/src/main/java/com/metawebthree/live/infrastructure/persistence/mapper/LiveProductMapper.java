package com.metawebthree.live.infrastructure.persistence.mapper;

import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Update;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.live.domain.model.LiveProduct;

@Mapper
public interface LiveProductMapper extends BaseMapper<LiveProduct> {

    @Update("""
        UPDATE tb_live_product
        SET stock = stock - #{quantity}, update_time = CURRENT_TIMESTAMP
        WHERE id = #{liveProductId} AND status = 1 AND stock >= #{quantity}
        """)
    int reservePromotionStock(@Param("liveProductId") Long liveProductId,
                              @Param("quantity") Integer quantity);

    @Update("""
        UPDATE tb_live_product
        SET stock = stock + #{quantity}, update_time = CURRENT_TIMESTAMP
        WHERE id = #{liveProductId}
        """)
    int restorePromotionStock(@Param("liveProductId") Long liveProductId,
                              @Param("quantity") Integer quantity);
}
