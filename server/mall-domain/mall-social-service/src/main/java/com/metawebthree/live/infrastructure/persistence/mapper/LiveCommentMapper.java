package com.metawebthree.live.infrastructure.persistence.mapper;

import org.apache.ibatis.annotations.Mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.live.domain.model.LiveComment;

@Mapper
public interface LiveCommentMapper extends BaseMapper<LiveComment> {
}
