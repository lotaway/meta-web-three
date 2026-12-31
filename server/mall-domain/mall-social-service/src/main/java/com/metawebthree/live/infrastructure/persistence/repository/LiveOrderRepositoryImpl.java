package com.metawebthree.live.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.live.domain.model.LiveOrder;
import com.metawebthree.live.domain.repository.LiveOrderRepository;
import com.metawebthree.live.infrastructure.persistence.mapper.LiveOrderMapper;

@Repository
public class LiveOrderRepositoryImpl implements LiveOrderRepository {

    private final LiveOrderMapper mapper;

    public LiveOrderRepositoryImpl(LiveOrderMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public LiveOrder save(LiveOrder order) {
        if (order.getId() == null) {
            order.setId(IdWorker.getId());
        }
        if (mapper.selectById(order.getId()) == null) {
            mapper.insert(order);
        } else {
            mapper.updateById(order);
        }
        return order;
    }

    @Override
    public LiveOrder findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public LiveOrder findByOrderId(Long orderId) {
        if (orderId == null) return null;
        return mapper.selectOne(new LambdaQueryWrapper<LiveOrder>()
                .eq(LiveOrder::getOrderId, orderId));
    }

    @Override
    public boolean claimCancellation(Long orderId, Long userId) {
        return orderId != null && userId != null && mapper.claimCancellation(orderId, userId) == 1;
    }

    @Override
    public boolean claimPendingCancellation(Long orderId) {
        return orderId != null && mapper.claimPendingCancellation(orderId) == 1;
    }

    @Override
    public List<LiveOrder> findPendingCancellations() {
        return mapper.selectList(new LambdaQueryWrapper<LiveOrder>()
                .eq(LiveOrder::getStatus, 3)
                .orderByAsc(LiveOrder::getId)
                .last("LIMIT 100"));
    }

    @Override
    public long countPendingCancellations(int threshold) {
        return mapper.countPendingCancellations(threshold);
    }

    @Override
    public LiveOrder findByUserIdAndRequestId(Long userId, String requestId) {
        if (userId == null || requestId == null || requestId.isBlank()) return null;
        return mapper.selectOne(new LambdaQueryWrapper<LiveOrder>()
                .eq(LiveOrder::getUserId, userId)
                .eq(LiveOrder::getRequestId, requestId));
    }

    @Override
    public List<LiveOrder> findByRoomId(Long roomId) {
        if (roomId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveOrder>()
                .eq(LiveOrder::getRoomId, roomId));
    }

    @Override
    public List<LiveOrder> findByUserId(Long userId) {
        if (userId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveOrder>()
                .eq(LiveOrder::getUserId, userId));
    }

    @Override
    public List<LiveOrder> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<>());
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
