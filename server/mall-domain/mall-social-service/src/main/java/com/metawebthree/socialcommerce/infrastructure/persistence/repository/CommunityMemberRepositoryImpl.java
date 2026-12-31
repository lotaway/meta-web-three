package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.CommunityMemberDO;
import com.metawebthree.socialcommerce.domain.repository.CommunityMemberRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.CommunityMemberMapper;

@Repository
public class CommunityMemberRepositoryImpl implements CommunityMemberRepository {

    private final CommunityMemberMapper mapper;

    public CommunityMemberRepositoryImpl(CommunityMemberMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(CommunityMemberDO member) {
        if (member.getId() == null) {
            member.setId(IdWorker.getId());
        }
        mapper.insert(member);
    }

    @Override
    public void update(CommunityMemberDO member) {
        if (member.getId() != null) {
            mapper.updateById(member);
        }
    }

    @Override
    public CommunityMemberDO findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public CommunityMemberDO findByCommunityIdAndUserId(Long communityId, Long userId) {
        return mapper.selectOne(new LambdaQueryWrapper<CommunityMemberDO>()
                .eq(CommunityMemberDO::getCommunityId, communityId)
                .eq(CommunityMemberDO::getUserId, userId));
    }

    @Override
    public List<CommunityMemberDO> findByCommunityId(Long communityId) {
        return mapper.selectList(new LambdaQueryWrapper<CommunityMemberDO>()
                .eq(CommunityMemberDO::getCommunityId, communityId));
    }

    @Override
    public List<CommunityMemberDO> findByUserId(Long userId) {
        return mapper.selectList(new LambdaQueryWrapper<CommunityMemberDO>()
                .eq(CommunityMemberDO::getUserId, userId));
    }

    @Override
    public List<CommunityMemberDO> findByRole(String role) {
        return mapper.selectList(new LambdaQueryWrapper<CommunityMemberDO>()
                .eq(CommunityMemberDO::getRole, role));
    }

    @Override
    public Boolean existsByCommunityIdAndUserId(Long communityId, Long userId) {
        return mapper.selectCount(new LambdaQueryWrapper<CommunityMemberDO>()
                .eq(CommunityMemberDO::getCommunityId, communityId)
                .eq(CommunityMemberDO::getUserId, userId)) > 0;
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
