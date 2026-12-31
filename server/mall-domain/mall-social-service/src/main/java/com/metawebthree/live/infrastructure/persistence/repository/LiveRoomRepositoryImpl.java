package com.metawebthree.live.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.live.domain.model.LiveRoom;
import com.metawebthree.live.domain.repository.LiveRoomRepository;
import com.metawebthree.live.infrastructure.persistence.mapper.LiveRoomMapper;

@Repository
public class LiveRoomRepositoryImpl implements LiveRoomRepository {

    private final LiveRoomMapper mapper;

    public LiveRoomRepositoryImpl(LiveRoomMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public LiveRoom save(LiveRoom room) {
        if (room.getId() == null) {
            room.setId(IdWorker.getId());
        }
        if (mapper.selectById(room.getId()) == null) {
            mapper.insert(room);
        } else {
            mapper.updateById(room);
        }
        return room;
    }

    @Override
    public LiveRoom findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public List<LiveRoom> findByAnchorId(Long anchorId) {
        if (anchorId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveRoom>()
                .eq(LiveRoom::getAnchorId, anchorId));
    }

    @Override
    public List<LiveRoom> findByStatus(Integer status) {
        if (status == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveRoom>()
                .eq(LiveRoom::getStatus, status));
    }

    @Override
    public List<LiveRoom> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<>());
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
