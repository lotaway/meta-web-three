package com.metawebthree.socialcommerce.infrastructure.persistence.repository;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.socialcommerce.domain.model.ShareRewardSettlementDO;
import com.metawebthree.socialcommerce.domain.repository.ShareRewardSettlementRepository;
import com.metawebthree.socialcommerce.infrastructure.persistence.mapper.ShareRewardSettlementMapper;

@Repository
public class ShareRewardSettlementRepositoryImpl implements ShareRewardSettlementRepository {

    private final ShareRewardSettlementMapper mapper;

    public ShareRewardSettlementRepositoryImpl(ShareRewardSettlementMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public ShareRewardSettlementDO findByShareRecordIdAndOrderId(Long shareRecordId, Long orderId) {
        return mapper.selectOne(new LambdaQueryWrapper<ShareRewardSettlementDO>()
                .eq(ShareRewardSettlementDO::getShareRecordId, shareRecordId)
                .eq(ShareRewardSettlementDO::getOrderId, orderId));
    }

    @Override
    public void save(ShareRewardSettlementDO settlement) {
        if (settlement.getId() == null) {
            settlement.setId(IdWorker.getId());
        }
        mapper.insert(settlement);
    }
}
