package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.DistributionRelationDO;
import com.metawebthree.socialcommerce.domain.repository.DistributionRelationRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.DistributionRelationMapper;

@Repository
public class DistributionRelationRepositoryImpl implements DistributionRelationRepository {

    private final DistributionRelationMapper mapper;

    public DistributionRelationRepositoryImpl(DistributionRelationMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(DistributionRelationDO relation) {
        if (relation.getId() == null) {
            relation.setId(IdWorker.getId());
        }
        mapper.insert(relation);
    }

    @Override
    public void update(DistributionRelationDO relation) {
        if (relation.getId() != null) {
            mapper.updateById(relation);
        }
    }

    @Override
    public DistributionRelationDO findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public DistributionRelationDO findByUserId(Long userId) {
        return mapper.selectOne(new LambdaQueryWrapper<DistributionRelationDO>()
                .eq(DistributionRelationDO::getUserId, userId));
    }

    @Override
    public List<DistributionRelationDO> findByReferrerId(Long referrerId) {
        return mapper.selectList(new LambdaQueryWrapper<DistributionRelationDO>()
                .eq(DistributionRelationDO::getReferrerId, referrerId));
    }

    @Override
    public List<DistributionRelationDO> findByRootReferrerId(Long rootReferrerId) {
        return mapper.selectList(new LambdaQueryWrapper<DistributionRelationDO>()
                .eq(DistributionRelationDO::getRootReferrerId, rootReferrerId));
    }

    @Override
    public Boolean existsByUserId(Long userId) {
        return mapper.selectCount(new LambdaQueryWrapper<DistributionRelationDO>()
                .eq(DistributionRelationDO::getUserId, userId)) > 0;
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
