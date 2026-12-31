package com.metawebthree.socialcommerce.infrastructure.persistence.mapper;

import org.apache.ibatis.annotations.Mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.socialcommerce.domain.model.DistributionRelationDO;

@Mapper
public interface DistributionRelationMapper extends BaseMapper<DistributionRelationDO> {
}
