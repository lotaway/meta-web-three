package com.metawebthree.live.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.live.domain.model.LiveComment;
import com.metawebthree.live.domain.repository.LiveCommentRepository;
import com.metawebthree.live.infrastructure.persistence.mapper.LiveCommentMapper;

@Repository
public class LiveCommentRepositoryImpl implements LiveCommentRepository {

    private final LiveCommentMapper mapper;

    public LiveCommentRepositoryImpl(LiveCommentMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public LiveComment save(LiveComment comment) {
        if (comment.getId() == null) {
            comment.setId(IdWorker.getId());
        }
        mapper.insert(comment);
        return comment;
    }

    @Override
    public LiveComment findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public List<LiveComment> findByRoomId(Long roomId) {
        if (roomId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveComment>()
                .eq(LiveComment::getRoomId, roomId));
    }

    @Override
    public List<LiveComment> findByUserId(Long userId) {
        if (userId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveComment>()
                .eq(LiveComment::getUserId, userId));
    }

    @Override
    public List<LiveComment> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<>());
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
