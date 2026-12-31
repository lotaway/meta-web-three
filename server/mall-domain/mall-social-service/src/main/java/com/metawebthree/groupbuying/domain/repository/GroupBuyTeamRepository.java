package com.metawebthree.groupbuying.domain.repository;

import java.util.List;
import java.sql.Timestamp;
import com.metawebthree.groupbuying.domain.model.GroupBuyTeamDO;

public interface GroupBuyTeamRepository {
    void save(GroupBuyTeamDO team);
    void update(GroupBuyTeamDO team);
    GroupBuyTeamDO findById(Long id);
    GroupBuyTeamDO findByActivityIdAndLeaderIdAndRequestId(Long activityId, Long leaderId, String requestId);
    GroupBuyTeamDO findByTeamNo(String teamNo);
    List<GroupBuyTeamDO> findByLeaderId(Long leaderId);
    List<GroupBuyTeamDO> findByActivityId(Long activityId);
    List<GroupBuyTeamDO> findByStatus(String status);
    List<GroupBuyTeamDO> findExpiredPendingTeams(Timestamp now);
    long countExpiredPendingTeams(Timestamp now, int threshold);
    boolean claimExpiry(Long teamId, Timestamp now);
    void delete(Long id);
}