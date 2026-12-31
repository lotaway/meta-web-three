package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.CommunityDO;
import com.metawebthree.socialcommerce.domain.repository.CommunityRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.CommunityMapper;

@Repository
public class CommunityRepositoryImpl implements CommunityRepository {

    private final CommunityMapper mapper;

    public CommunityRepositoryImpl(CommunityMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(CommunityDO community) {
        if (community.getId() == null) {
            community.setId(IdWorker.getId());
        }
        mapper.insert(community);
    }

    @Override
    public void update(CommunityDO community) {
        if (community.getId() != null) {
            mapper.updateById(community);
        }
    }

    @Override
    public CommunityDO findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public CommunityDO findByInviteCode(String inviteCode) {
        return mapper.selectOne(new LambdaQueryWrapper<CommunityDO>()
                .eq(CommunityDO::getInviteCode, inviteCode));
    }

    @Override
    public List<CommunityDO> findByOwnerId(Long ownerId) {
        return mapper.selectList(new LambdaQueryWrapper<CommunityDO>()
                .eq(CommunityDO::getOwnerId, ownerId));
    }

    @Override
    public List<CommunityDO> findByStatus(String status) {
        return mapper.selectList(new LambdaQueryWrapper<CommunityDO>()
                .eq(CommunityDO::getStatus, status));
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
