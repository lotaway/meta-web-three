package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.ShareRewardConfigDO;
import com.metawebthree.socialcommerce.domain.repository.ShareRewardConfigRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.ShareRewardConfigMapper;

@Repository
public class ShareRewardConfigRepositoryImpl implements ShareRewardConfigRepository {

    private final ShareRewardConfigMapper mapper;

    public ShareRewardConfigRepositoryImpl(ShareRewardConfigMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(ShareRewardConfigDO config) {
        if (config.getId() == null) {
            config.setId(IdWorker.getId());
        }
        mapper.insert(config);
    }

    @Override
    public void update(ShareRewardConfigDO config) {
        if (config.getId() != null) {
            mapper.updateById(config);
        }
    }

    @Override
    public ShareRewardConfigDO findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public ShareRewardConfigDO findActiveConfig() {
        return mapper.selectOne(new LambdaQueryWrapper<ShareRewardConfigDO>()
                .eq(ShareRewardConfigDO::getStatus, 1)
                .last("LIMIT 1"));
    }

    @Override
    public List<ShareRewardConfigDO> findByStatus(Integer status) {
        return mapper.selectList(new LambdaQueryWrapper<ShareRewardConfigDO>()
                .eq(ShareRewardConfigDO::getStatus, status));
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
