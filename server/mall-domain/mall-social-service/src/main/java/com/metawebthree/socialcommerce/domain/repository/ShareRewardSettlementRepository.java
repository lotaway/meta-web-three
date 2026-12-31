package com.metawebthree.socialcommerce.domain.repository;

import com.metawebthree.socialcommerce.domain.model.ShareRewardSettlementDO;

public interface ShareRewardSettlementRepository {
    ShareRewardSettlementDO findByShareRecordIdAndOrderId(Long shareRecordId, Long orderId);
    void save(ShareRewardSettlementDO settlement);
}
