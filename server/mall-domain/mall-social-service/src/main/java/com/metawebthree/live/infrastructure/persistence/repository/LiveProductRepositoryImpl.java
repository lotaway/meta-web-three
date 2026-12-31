package com.metawebthree.live.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.live.domain.model.LiveProduct;
import com.metawebthree.live.domain.repository.LiveProductRepository;
import com.metawebthree.live.infrastructure.persistence.mapper.LiveProductMapper;

@Repository
public class LiveProductRepositoryImpl implements LiveProductRepository {

    private final LiveProductMapper mapper;

    public LiveProductRepositoryImpl(LiveProductMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public LiveProduct save(LiveProduct product) {
        if (product.getId() == null) {
            product.setId(IdWorker.getId());
        }
        if (mapper.selectById(product.getId()) == null) {
            mapper.insert(product);
        } else {
            mapper.updateById(product);
        }
        return product;
    }

    @Override
    public LiveProduct findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public boolean reservePromotionStock(Long liveProductId, Integer quantity) {
        return liveProductId != null && quantity != null && quantity > 0
                && mapper.reservePromotionStock(liveProductId, quantity) == 1;
    }

    @Override
    public boolean restorePromotionStock(Long liveProductId, Integer quantity) {
        return liveProductId != null && quantity != null && quantity > 0
                && mapper.restorePromotionStock(liveProductId, quantity) == 1;
    }

    @Override
    public List<LiveProduct> findByRoomId(Long roomId) {
        if (roomId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveProduct>()
                .eq(LiveProduct::getRoomId, roomId));
    }

    @Override
    public List<LiveProduct> findByProductId(Long productId) {
        if (productId == null) return List.of();
        return mapper.selectList(new LambdaQueryWrapper<LiveProduct>()
                .eq(LiveProduct::getProductId, productId));
    }

    @Override
    public List<LiveProduct> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<>());
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
