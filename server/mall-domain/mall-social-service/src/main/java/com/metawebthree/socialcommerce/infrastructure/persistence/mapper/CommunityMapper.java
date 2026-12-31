package com.metawebthree.socialcommerce.infrastructure.persistence.mapper;

import org.apache.ibatis.annotations.Mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.socialcommerce.domain.model.CommunityDO;

@Mapper
public interface CommunityMapper extends BaseMapper<CommunityDO> {
}
