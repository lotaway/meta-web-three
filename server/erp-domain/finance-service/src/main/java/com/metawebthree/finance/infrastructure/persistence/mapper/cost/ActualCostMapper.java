package com.metawebthree.finance.infrastructure.persistence.mapper.cost;

import org.apache.ibatis.annotations.Mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.finance.domain.entity.cost.ActualCost;

@Mapper
public interface ActualCostMapper extends BaseMapper<ActualCost> {
}
