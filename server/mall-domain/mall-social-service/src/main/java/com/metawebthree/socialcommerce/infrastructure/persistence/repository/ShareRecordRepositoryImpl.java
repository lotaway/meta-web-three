package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.ShareRecordDO;
import com.metawebthree.socialcommerce.domain.repository.ShareRecordRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.ShareRecordMapper;

@Repository
public class ShareRecordRepositoryImpl implements ShareRecordRepository {

    private final ShareRecordMapper mapper;

    public ShareRecordRepositoryImpl(ShareRecordMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(ShareRecordDO record) {
        if (record.getId() == null) {
            record.setId(IdWorker.getId());
        }
        mapper.insert(record);
    }

    @Override
    public void update(ShareRecordDO record) {
        if (record.getId() != null) {
            mapper.updateById(record);
        }
    }

    @Override
    public ShareRecordDO findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public List<ShareRecordDO> findBySharerId(Long sharerId) {
        return mapper.selectList(new LambdaQueryWrapper<ShareRecordDO>()
                .eq(ShareRecordDO::getSharerId, sharerId));
    }

    @Override
    public List<ShareRecordDO> findBySharedItemIdAndType(Long itemId, String itemType) {
        return mapper.selectList(new LambdaQueryWrapper<ShareRecordDO>()
                .eq(ShareRecordDO::getSharedItemId, itemId)
                .eq(ShareRecordDO::getItemType, itemType));
    }

    @Override
    public ShareRecordDO findByShareUrl(String shareUrl) {
        return mapper.selectOne(new LambdaQueryWrapper<ShareRecordDO>()
                .eq(ShareRecordDO::getShareUrl, shareUrl));
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
