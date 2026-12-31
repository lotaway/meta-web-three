package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.DistributionRewardDO;
import com.metawebthree.socialcommerce.domain.repository.DistributionRewardRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.DistributionRewardMapper;

@Repository
public class DistributionRewardRepositoryImpl implements DistributionRewardRepository {

    private final DistributionRewardMapper mapper;

    public DistributionRewardRepositoryImpl(DistributionRewardMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(DistributionRewardDO reward) {
        if (reward.getId() == null) {
            reward.setId(IdWorker.getId());
        }
        mapper.insert(reward);
    }

    @Override
    public void update(DistributionRewardDO reward) {
        if (reward.getId() != null) {
            mapper.updateById(reward);
        }
    }

    @Override
    public DistributionRewardDO findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public List<DistributionRewardDO> findByReferrerId(Long referrerId) {
        return mapper.selectList(new LambdaQueryWrapper<DistributionRewardDO>()
                .eq(DistributionRewardDO::getReferrerId, referrerId));
    }

    @Override
    public List<DistributionRewardDO> findByOrderId(Long orderId) {
        return mapper.selectList(new LambdaQueryWrapper<DistributionRewardDO>()
                .eq(DistributionRewardDO::getOrderId, orderId));
    }

    @Override
    public List<DistributionRewardDO> findByStatus(String status) {
        return mapper.selectList(new LambdaQueryWrapper<DistributionRewardDO>()
                .eq(DistributionRewardDO::getStatus, status));
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
